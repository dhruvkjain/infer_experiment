# Report evidence and ready-to-paste text (T4 results with `cached_scaled`)

This file collects the measured tables, reproduction commands, and analysis for `report.pdf`, mapped to the four report checks in `evaluation.md` (5 points each). All numbers below come from measured Tesla T4 runs at commit `38f9633` (`torch 2.12.0+cu126`, `transformers 5.15.1`, Qwen2.5-1.5B revision `8faed761d45a263340a0528343f099c05c9a4323`, FP16). Public traces are practice only: the official latency and correctness scores use the judge's 4 hidden Burst and 4 hidden Pressure traces.

## 1. Reproduction commands and artifact map

Documented public practice command (run from the submitted commit on a Colab T4 runtime):

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python benchmark/practice.py --public-inputs public-inputs.json --out results/practice.json --trials 3 --canary
```

`practice.py` defaults used by this command: `--variants baseline optimized ablation`, `--workloads burst pressure`, `--device cuda`. Running `baseline` in the same invocation is essential: `practice.py` only compares against reference tokens when `baseline` runs (`--variants optimized` alone prints `exact_fraction=1.0` unconditionally). Each `practice.py` variant runs 3 timed replays with fresh engine/KV state after warmup outside the timed region; primary metrics are medians over the 3 trials.

Auxiliary evidence commands (outputs under `results/public_inputs/` and `results/profile/`):

```bash
# T4 bit-exactness sweep: cached_scaled vs F.scaled_dot_product_attention
python benchmark/check_decode_cached.py --device cuda --sweep --seeds 5

# Summaries, official guards, and interleaved DECODE_CACHED_SCALED A/B
python benchmark/run_public_inputs.py --public-inputs public-inputs.json \
  --out-dir results/public_inputs --trials 3 --canary --check --ab-cached --ab-rounds 3
```

Where each artifact lives in the repository:

- `results/practice.json` (identical copy in `results/public_inputs/practice.json`): raw `practice.py` output — per-request token IDs, commit timestamps, per-trial `metrics` and `counters`, `exact_fraction`, `peak_allocated_mib` for every trial of all three variants on both workloads.
- `results/public_inputs/summary.md` and `summary.json`: medians, primary and makespan speedups, official 125% guard checks, normalized trace scores, and the interleaved A/B table.
- `results/public_inputs/sweep-ab.jsonl` and `sweep-ab.log`: raw per-round `ab_sweep.py` records for `DECODE_CACHED_SCALED=1` vs `0` (includes schedule hashes `chunks`, `exact`, `peak_mib`).
- `results/public_inputs/check.log`: T4 bit-exactness sweep result (`4155 of 4155 lengths/seeds bit-identical to SDPA`, `ALL CHECKS PASSED on cuda (torch.float16, 3 layers)`).
- `results/profile/`: `decode-bench.json`/`.txt` (interleaved fixed-position decode microbenchmark), `*-summary.json` (clean uninstrumented metrics plus phase timings and `forwards_summary`), `*-steps.csv`, `nsys-burst.txt`, `nsys-pressure.txt`, `ncu-decode1.txt`, `ncu-decode4.txt`, `ncu-chunk128.txt` and `ncu-raw-*.txt`. Large `.ncu-rep` and `*-trace.json` captures are excluded from git via `.gitignore`.

## 2. Main public results (medians over 3 timed trials)

Primary metrics follow `evaluation.md`: Burst = p95 TTFT over all requests (`p95_ttft_ms`); Pressure = p95 across the four steady streams of each stream's maximum consecutive-token gap (`p95_worst_gap_ms`). Makespan is final commit minus earliest scheduled arrival. Normalized trace score is `s = 20 * min(1, B / (2 * T))` for latency-eligible traces (`evaluation.md` line 40; family score is the mean of four such normalized scores). `T` is the optimized median on the scored variant row.

| Workload | Variant | p95 TTFT (ms) | p95 worst gap (ms) | Makespan (ms) | Primary speedup vs baseline | Makespan speedup | Exact min (3 runs) | Guards (125%) | Normalized score /20 | Peak allocated MiB (median) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Burst | baseline | 8687.4 | — | 12095.0 | 1.00x | 1.00x | 1.000 (ref) | — | 10.00 | 3216 |
| Burst | optimized | 2241.2 | — | 5078.8 | **3.88x** | **2.38x** | 1.000 | OK | **20.00** | 7837 |
| Burst | ablation | 3336.1 | — | 5012.6 | 2.60x | 2.41x | 1.000 | OK | 20.00 | 7836 |
| Pressure | baseline | 12623.9 | 421.4 | 14038.3 | — | 1.00x | 1.000 (ref) | — | 10.00 | 3230 |
| Pressure | optimized | 5261.5 | 97.3 | 6432.1 | **4.33x** (gap) | **2.18x** | 1.000 | OK | **20.00** | 7837 |
| Pressure | ablation | 5460.9 | 147.2 | 6399.8 | 2.86x (gap) | 2.19x | 1.000 | OK | 20.00 | 7836 |

Per-trial primary values (shows trial-to-trial spread, not just medians):

| Workload | Variant | Trial 0 | Trial 1 | Trial 2 | Makespan trials (ms) |
| --- | --- | ---: | ---: | ---: | --- |
| Burst p95 TTFT | baseline | 8461.6 | 8687.4 | 8727.1 | 12033.0 / 12095.0 / 12242.3 |
| Burst p95 TTFT | optimized | 2227.9 | 2246.4 | 2241.2 | 5061.8 / 5078.8 / 5079.7 |
| Burst p95 TTFT | ablation | 3336.1 | 3312.9 | 3339.0 | 5012.6 / 4995.5 / 5033.1 |
| Pressure p95 gap | baseline | 421.4 | 486.0 | 421.0 | 14124.6 / 14038.3 / 13855.0 |
| Pressure p95 gap | optimized | 97.5 | 97.2 | 97.3 | 6432.1 / 6412.4 / 6445.2 |
| Pressure p95 gap | ablation | 146.9 | 147.2 | 147.2 | 6375.1 / 6399.8 / 6419.1 |

Guard margins: optimized median makespan is 42.0% of baseline on Burst (limit 125%) and 45.8% on Pressure (limit 125%); optimized median p95 TTFT is 41.7% of baseline on Pressure (limit 125%). Qwen canary passed (`[16, 13, 220, 16]`).

Note on scoring baseline: `baseline` parity yields `20 * min(1, B / 2B) = 10.00` normalized points per trace, so exact baseline parity across all hidden traces scores `30 + 10 + 10 = 50/70` on the numerical subtotal (`evaluation.md` line 44). Full points on a trace require `B / T >= 2` as well as exactness in all 3 runs and all guards. Both public traces reach 20/20 even for `ablation` because their 2.60x and 2.86x primary speedups exceed 2x; therefore public points alone do not differentiate further speedups, and margin above 2x (3.88x on Burst, 4.33x on Pressure) is what protects hidden-trace scores.

---

## 3. Ready-to-paste report sections by rubric row

### 3.1 Rerunnable submission (5 points)

Paste/adapt this paragraph into the report's methodology or reproducibility section:

> All reported public practice measurements were produced on a Google Colab NVIDIA Tesla T4 (`torch 2.12.0+cu126`, `transformers 5.15.1`, FP16 weights of `Qwen/Qwen2.5-1.5B` pinned to revision `8faed761d45a263340a0528343f099c05c9a4323`) starting from commit `<INSERT SUBMITTED COMMIT HASH AFTER COMMITTING>`. After cloning the repository at that commit, the documented commands `python benchmark/setup_t4.py`, `python benchmark/prepare_inputs.py --out public-inputs.json` and `python benchmark/practice.py --public-inputs public-inputs.json --out results/practice.json --trials 3 --canary` regenerate `results/practice.json` in roughly 4–5 minutes including model load and warmups. Each variant runs three fresh timed replays on both public traces after untimed warmup; we report the median of each metric across the three trials. `baseline` is always included in `--variants` so that exactness is measured by comparing complete token sequences and token counts against reference runs rather than using the default value reported when no reference is present. The committed `results/practice.json` is the verbatim output of this run, and `results/public_inputs/` contains the summary tables and interleaved ablation records. The judged entry point is unchanged: the evaluation harness calls `submission.py::make_engine(context, variant)` for variants `optimized` and `ablation`, and `cached_scaled` is enabled by default in `engine/config.py` (`DECODE_CACHED_SCALED = True`).

Remember to replace `<INSERT SUBMITTED COMMIT HASH AFTER COMMITTING>` with the actual final commit hash once you commit and push (if you amend commit metadata after testing code that is unchanged, the code state is identical; ideally run `practice.py` once on the exact final commit or verify `git diff` on `engine/` and `submission.py` is empty).

### 3.2 Controlled comparison (5 points)

Required comparison table: use the tables in **Section 2** above (`baseline`, `optimized`, `ablation` on both public traces, with environment fixed on one Tesla T4 and identical `public-inputs.json`).

Describe the ablation honestly and precisely (this avoids overclaiming that the built-in `ablation` toggles only one line of code, and pairs it with a true single-mechanism kernel ablation):

> We compare three variants on identical public inputs and the same T4 environment. `baseline` is the supplied target-only FIFO reference engine (at most 8 active requests, one 128-token prefill chunk per step, one request per forward). `optimized` and `ablation` share the exact same forward pass, CUDA graph segments, static KV cache, prefix cache and `cached_scaled` attention path, and differ only in scheduling policy (`engine/scheduler.py:104–137`). Specifically, `ablation` replaces the jitter-capped adaptive chunk planner with a fixed 128-token prefill chunk, restricts each step to a single prefill request (`prefill_reqs[:1]`), and disables the decode admission cap (`DECODE_CAP`) so all decoding streams join every decode batch. Because `ablation` bundles those three aspects of fixed scheduling together, we also include a second, strictly single-mechanism ablation below that toggles only the decode attention kernel (`DECODE_CACHED_SCALED`) while holding the scheduler, workload and process environment fixed.
>
> Across all three timed runs on both workloads, `optimized` and `ablation` are exact for every request (`exact_fraction = 1.0` against `baseline` in all 6 of 6 optimized runs and 6 of 6 ablation runs), and both pass the official makespan and p95 TTFT guards by wide margins (optimized makespan is 42–46% of baseline). `optimized` reduces Burst p95 TTFT from 8687.4 ms to 2241.2 ms (3.88x) and Pressure p95 worst gap from 421.4 ms to 97.3 ms (4.33x). Relative to `ablation`, `optimized` lowers Burst p95 TTFT by a further 32.8% (3336.1 -> 2241.2 ms) and Pressure p95 worst gap by a further 33.9% (147.2 -> 97.3 ms) at essentially unchanged makespan (Burst 5012.6 -> 5078.8 ms, +1.3%; Pressure 6399.8 -> 6432.1 ms, +0.5%).

Single-mechanism ablation of `cached_scaled` (`DECODE_CACHED_SCALED=1` vs `0`, interleaved in one process via `benchmark/ab_sweep.py` with 3 rounds, fresh KV state each round, `exact=1.0` in all rounds, identical schedule hashes `8157d460` for Burst and `a35c18cc` for Pressure across all rounds):

| Workload | `DECODE_CACHED_SCALED` | Primary metric per round (ms) | Primary median (ms) | Makespan per round (ms) | Makespan median (ms) | Exact min | Peak MiB |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| Burst (p95 TTFT) | 1 (FP32 cached K/V) | 2288.6 / 2307.2 / 2320.2 | **2307.2** | 5166.5 / 5200.4 / 5230.9 | 5200.4 | 1.0 | 7837 |
| Burst (p95 TTFT) | 0 (SDPA decode) | 2472.4 / 2502.4 / 2500.7 | **2500.7** | 5637.3 / 5693.4 / 5691.5 | 5691.5 | 1.0 | 3473 |
| Pressure (p95 gap) | 1 (FP32 cached K/V) | 97.3 / 100.1 / 98.0 | **98.0** | 6446.3 / 6489.3 / 6521.3 | 6489.3 | 1.0 | 7837 |
| Pressure (p95 gap) | 0 (SDPA decode) | 101.6 / 103.3 / 104.3 | **103.3** | 7066.9 / 7114.3 / 7104.9 | 7104.9 | 1.0 | 3478 |

Use direct paired `1` vs `0` comparisons from this sweep (not the per-row `speedup` ratios from `ab_sweep.py`, which are computed against a separate baseline run inside that script):

- Burst p95 TTFT: 2500.7 -> 2307.2 ms median (**1.084x speedup**, −7.7% latency); round ranges do not overlap (`2288.6–2320.2` vs `2472.4–2502.4` ms). Burst makespan drops 5691.5 -> 5200.4 ms (−8.6%).
- Pressure p95 worst gap: 103.3 -> 98.0 ms median (**−5.1%**); round ranges do not overlap (`97.3–100.1` vs `101.6–104.3` ms). Pressure p95 TTFT drops 5782.6 -> 5318.5 ms (−8.0%) and makespan drops 7104.9 -> 6489.3 ms (−8.7%).

> Single-mechanism ablation summary text for report:
> Toggling only `IIPC_DECODE_CACHED_SCALED` between `1` and `0` in an interleaved sweep leaves scheduling completely unchanged (identical schedule hashes `8157d460` on Burst and `a35c18cc` on Pressure in every round) and keeps every run exact (`exact = 1.0` in all rounds). Enabling the cached FP32 K/V decode path reduces Burst p95 TTFT by 7.7% (2500.7 -> 2307.2 ms median, 1.084x) and Pressure p95 worst inter-token gap by 5.1% (103.3 -> 98.0 ms median), with non-overlapping per-round min/max intervals on both primary metrics, and lowers makespan by 8.6% on Burst and 8.7% on Pressure. The cost is memory: peak allocated GPU memory rises by 4,364 MiB (3473 -> 7837 MiB), matching the 4,369 MiB FP32 mirror pool (`kv32`) allocated once at engine construction.

### 3.3 Measurement to mechanism (5 points)

Evidence block A — scheduler policy to latency via engine counters (`counters` in `results/practice.json`):

Median counters across the 3 trials (source: `practice.json` -> `workloads[w][variant].trials[i].counters`):

| Counter (median of 3 trials) | Burst optimized | Burst ablation | Pressure optimized | Pressure ablation |
| --- | ---: | ---: | ---: | ---: |
| `avg_chunk_tokens` | 39.90 | 128.00 | 72.28 | 128.00 |
| `avg_step_ms` | 65.92 | 86.39 | 75.63 | 101.55 |
| `forwards` | 97 | 81 | 129 | 110 |
| `prefix_tokens_reused` | 768 | 768 | 512 | 512 |
| `per_token_ms` (planner estimate) | 0.017 | 0.012 | 0.002 | 0.002 |
| `jitter_misses` | 75 | 55 | 82 | 58 |

Code responsible: `engine/scheduler.py:107–119` (`capped` decode admission and `ablation` branch `prefill_reqs[:1]` with `config.FIXED_CHUNK = 128`) and `engine/scheduler.py:128–137` (adaptive `chunk` computed from `JITTER_MS` budget divided by measured `per_token_ms`, aligned with `CHUNK_ALIGN`).

> Paste-ready paragraph:
> The latency difference between `optimized` and `ablation` comes from prefill chunking and decode admission rather than from different kernels or different prefix-cache hits. The counters in `practice.json` show identical prefix reuse in both variants (`prefix_tokens_reused` = 768 on Burst and 512 on Pressure for both `optimized` and `ablation`), while `ablation` issues larger, longer prefills (`avg_chunk_tokens` = 128.0 vs 39.9 on Burst and 128.0 vs 72.3 on Pressure) with fewer total forward passes (`forwards` = 81 vs 97 on Burst, 110 vs 129 on Pressure). Because `ablation` also disables decode admission capping (`engine/scheduler.py:107`), decode batches are uncapped and steps take longer on average (`avg_step_ms` = 86.4 ms vs 65.9 ms on Burst, 101.5 ms vs 75.6 ms on Pressure). Longer steps delay first-token commits behind 128-token prefill blocks, which shows up directly as higher Burst p95 TTFT (3336.1 vs 2241.2 ms) and higher Pressure p95 worst gap (147.2 vs 97.3 ms), even though total prefill work is done slightly more efficiently per token in `ablation` (`per_token_ms` estimate 0.012 vs 0.017 on Burst, yielding a 1.3% smaller Burst makespan of 5012.6 vs 5078.8 ms). This is the expected two-clock trade-off: sacrificing a small amount of throughput to cut prefill chunk size and cap concurrent decode work reduces tail TTFT and stream gaps without changing a single output token.

Evidence block B — `cached_scaled` mechanism to measured timing, memory and traces:

- **What the code does** (`engine/graphs.py:154–165, 187–208`; `engine/cache.py` `StaticKVCache.kv32`):
  - `StaticKVCache` allocates an FP32 mirror pool `kv32` of shape `(n_layers, 2, max_slots, n_heads, max_seq, head_dim)` = `(28, 2, 16, 12, 832, 128)` floats = 4,369 MiB when `DECODE_CACHED_SCALED` is on (FP16 model with GQA, 12 query heads / 2 KV heads, so 6 query heads per KV head).
  - On prefill and KV slot writes, K is cast to FP32 and multiplied by `k_factor = sqrt(attention scale)` and K/V are repeated across the 6 query-head group and stored in `kv32`.
  - At decode (`q == 1`), `ExactForward.run` skips `F.scaled_dot_product_attention` and computes `w = softmax((q.float() * k_factor) @ K32_row^T)` and `out = (w @ V32_row).to(fp16)` per request row over its exact unpadded length `end` (no padding mask changes reduction lengths). Because attention is eager between CUDA graph segments, outputs remain bit-identical to SDPA (verified below).
- **Trace and counter confirmation**:
  - `nsys` NVTX/kernel summaries (`results/profile/nsys-burst.txt`, `nsys-pressure.txt`, generated with `--mode nsys` on `optimized`, `DECODE_CACHED_SCALED=1`): decode attention appears inline as `attn.qk_matmul`, `attn.av_matmul` and `attn.softmax` with **7,728 calls each** on Burst (= 276 decode row-steps × 28 layers) and **8,624 calls each** on Pressure (= 308 decode row-steps × 28 layers), while `attention (eager SDPA)` (`F.scaled_dot_product_attention`) is called only **658 times** on Burst and **1,308 times** on Pressure — all from prefill (`658 / 28 = 23.5` average SDPA layer calls per prefill span vs decode's 0 SDPA calls per row). In the `cached0` phase run (`results/profile/phases-burst-opt-cached0.txt`), by contrast, `attention (eager SDPA)` is called **8,386 times** (7,728 decode + 658 prefill).
  - Kernel shares (`ncu` SpeedOfLight summaries in `results/profile/ncu-decode1.txt` and `ncu-decode4.txt`, first 150 kernels of an ungraphed pos=256 decode at batch 1 and 4): FP16 linear-projection GEMVs account for **62.0%** (b=1) and **64.3%** (b=4) of GPU kernel time and run at **77.7%** and **81.1%** of peak DRAM throughput, whereas FP32 attention batched GEMVs account for only **3.8%** (b=1) and **7.9%** (b=4) and softmax for ~2.6% at b=4. Removing SDPA's FP16→FP32 casts and GQA expansion from that ~10% slice therefore yields a measurable but bounded end-to-end gain (~8–9% makespan reduction), not a multi-fold one.
  - Memory counter: `peak_allocated_mib` rises from a median of **3473 / 3478 MiB** (`DECODE_CACHED_SCALED=0`) to **7837 MiB** (`1`) in `sweep-ab.jsonl`, an increase of **+4,364 MiB** that matches the 4,369 MiB `kv32` tensor allocated once before timing (0.1% allocator-rounding difference).
  - Bit-exactness evidence: `results/public_inputs/check.log` (4,155/4,155 context-length/seed cases bit-identical to SDPA on CUDA FP16), `results/profile/decode-bench.json` (`bit_equal: true` for all 16 `(pos, batch)` combinations with `kv32_allocated=True`, asserted inside the interleaved timing script), and `exact_fraction = 1.0` on all timed `practice.py` and `ab_sweep.py` runs.

> Paste-ready paragraph:
> Profiling links the `cached_scaled` speedup to removing per-call cast/expand work from a small fraction of total kernel time, which explains both why it helps consistently and why the gain is bounded. With `cached_scaled` enabled, Nsight Systems traces show zero decode calls to `F.scaled_dot_product_attention`: decode attention appears instead as 7,728 (Burst) and 8,624 (Pressure) calls each of `qk_matmul`, `av_matmul` and `softmax` (one per decode row per layer), and SDPA calls only during prefill (658 and 1,308 calls). Nsight Compute SpeedOfLight counters on isolated decode steps show that FP16 linear projections dominate kernel execution (62.0% at batch 1 and 64.3% at batch 4, already at 78–81% of T4 DRAM bandwidth), while FP32 attention GEMVs are only 3.8–7.9% of kernel time and softmax about 2.6%. Eliminating SDPA's internal dtype casts and GQA head expansion from that slice improves Burst p95 TTFT by 7.7% and Pressure p95 worst gap by 5.1% in an interleaved ablation with identical schedules, at the cost of a fixed 4,369 MiB FP32 mirror pool (observed peak allocation increase +4,364 MiB, still leaving more than 7 GiB free on the 15 GiB T4). The path is exact on hardware: 4,155 of 4,155 sweep cases match SDPA bit-for-bit in FP16 on T4, and every timed request matches the reference.

### 3.4 Limits and interpretation (5 points)

`evaluation.md` explicitly awards full credit for a well-measured regression, surprising result or observed limit with a likely cause. We have three solid, quantified ones in the saved artifacts — use all three (or the first two prominently). All are real measured results, not hypothetical concerns.

Limit 1 — `cached_scaled` is **slower than SDPA at batch size 8 with short context** (`results/profile/decode-bench.json` / `.txt`, interleaved 5 rounds × 30 iterations, `kv32` allocated, bit-equality asserted on every point):

Ratio below is `sdpa batch ms / cached batch ms` (greater than 1 means `cached_scaled` is faster; less than 1 means `cached_scaled` is slower):

| `pos` (attend length `pos+1`) | Batch `b` | `cached_scaled` batch ms | `sdpa` batch ms | Ratio (`sdpa / cached`) | `cached_scaled` latency change vs SDPA | Bit-equal |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 128 (129 tokens) | 8 | 141.88 | 133.75 | **0.94x (slower)** | +6.1% time | True |
| 256 (257 tokens) | 8 | 142.12 | 137.60 | **0.97x (slower)** | +3.3% time | True |
| 512 (513 tokens) | 8 | 141.67 | 147.59 | **1.04x** | −4.0% time | True |
| 768 (769 tokens) | 8 | 143.93 | 162.04 | **1.13x** | −11.2% time | True |
| 768 (769 tokens) | 4 | 67.13 | 80.95 | **1.21x** | −17.1% time | True |
| 768 (769 tokens) | 1 | 19.79 | 23.10 | **1.17x** | −14.3% time | True |

Whole decode-forward wall time in `decode-bench` (`batch_ms` median per call) scales almost linearly with batch size `b` (at pos=128, `cached_scaled`: 18.72, 34.66, 64.29, 141.88 ms for b=1, 2, 4, 8; `sdpa`: 19.66, 36.70, 68.07, 133.75 ms), so larger `b` is substantially slower per forward even though GPU kernel efficiency improves.

Limit 2 — Pageable host-to-device copies and host synchronization dominate non-kernel overhead (`results/profile/nsys-burst.txt`, `nsys-pressure.txt`; measured with `nsys profile --trace=cuda,nvtx --cuda-graph-trace=node`, so host-side API durations include tracing overhead and graph node timestamps are inflated — absolute window 5,998 ms vs clean ~5,013 ms, ~20% nsys overhead):

- `cudaMemcpyAsync`: **927 calls taking 1,620.8 ms of host API time** (~1.75 ms/call) in Burst and **1,747 calls taking 2,180.8 ms** (~1.25 ms/call) in Pressure — roughly 27–30% of the traced replay window spent inside `cudaMemcpyAsync` on the host.
- `cudaStreamSynchronize`: 332 calls / 77.6 ms (Burst) and 381 calls / **445.6 ms** (Pressure).
- Code responsible: `ExactForward.run` creates fresh CPU `torch.tensor` objects from Python lists on every forward (`engine/graphs.py:156`: `self.inputs.copy_(torch.tensor(...))`; `engine/graphs.py:172–173`: `slots = torch.tensor(..., device=pool.device)` and `pos = torch.tensor(...)`), and `engine/forward.py:237` synchronizes argmax tokens back to host via `.tolist()` (`batch_forward` self span: host self 1,624 ms over 97 calls in Burst, mostly waiting on GPU, with only 1.8 ms of its own GPU kernel time). Pageable host memory cannot be transferred asynchronously with zero host blocking: each pageable H2D copy must stage and synchronize with the stream, preventing the host from running ahead to prepare the next scheduler step while the GPU is still executing the current forward.
- Mitigation identified (not yet applied to reported numbers): preallocate pinned (`pin_memory=True`) CPU staging buffers and GPU index tensors once per `ExactForward` and copy with `non_blocking=True`, plus write `kv32` slots without per-layer `repeat_interleave` allocation. These change only data movement, not reduction order, so they should preserve bit-exactness (must be re-verified on T4 before adoption).

Limit 3 — Non-interleaved timing drift across Colab T4 sessions and within hot sessions (`results/profile/*-summary.json` vs `results/public_inputs/sweep-ab.jsonl`):

- Across two T4 sessions on unchanged reference code, baseline Burst p95 TTFT moved from 8025.9 ms (`results/practice.json` at an earlier commit) to 8687.4 ms (+8.2%) and baseline Pressure p95 worst gap moved from 336.4 ms to 421.4 ms (+25.3%). Quoting only `speedup vs baseline` across sessions therefore overstates kernel improvements (e.g. Burst speedup vs baseline rose 3.30x -> 3.88x while absolute optimized p95 TTFT improved 2431.4 -> 2241.2 ms = 7.8%, and same-session interleaved A/B isolates 7.7% for `cached_scaled`).
- Within a single non-interleaved profiling subprocess, clean uninstrumented makespans also drifted upward across consecutive trials: `burst-optimized-cached1-summary.json` clean makespans were `[5390.5, 5662.8, 6002.8]` ms even though config was identical to the earlier `burst-optimized-summary.json` clean runs of `[5029.6, 4989.9, 5012.5]` ms. This is consistent with GPU thermal/power-state or shared-VM contention drift on Colab.
- Also an instrumentation artifact worth noting: in `phases` mode `forwards_summary`, `cached0` decode host p50 looks like 57.2 ms vs 21.9 ms for `cached1`, but that comparison is confounded by profiler spans: `cached0` wraps each per-row SDPA call in a traced span with CUDA timing events (7,728 extra decode SDPA spans per replay; `attention (eager SDPA)` host self time 2,650 ms vs 141 ms for prefill-only SDPA in `cached1`), while `cached1` decode attention executes inline without per-op spans. Clean conclusions therefore rely on uninstrumented interleaved runs (`ab_sweep.py`, `decode-bench`) and `practice.py` medians rather than span self-times.

> Paste-ready paragraph for "Limits and interpretation":
> Three measured limits bound what we can claim. First, `cached_scaled` is not uniformly faster than SDPA: in the interleaved decode microbenchmark (`results/profile/decode-bench.json`, bit-equality verified at every point, per-call batch timings) it is 6.1% slower at batch size 8 and context position 128 (141.9 vs 133.8 ms) and 3.3% slower at position 256 (142.1 vs 137.6 ms), while being 11.2% faster at position 768 at batch 8 (143.9 vs 162.0 ms) and 14–21% faster at batch 1–4 for long contexts. The cause is its data layout and loop structure: `kv32` stores K and V pre-repeated across all 12 query heads in FP32, so each decode step reads 12 heads × 4 bytes = 48 bytes per K/V position per stream (6x the bytes of reading 2 KV heads in FP16 before GQA expansion) and launches two matmuls and a softmax per row per layer (3 × 28 × b eager kernels per step). At batch 8 and short contexts, that extra memory traffic and launch count outweigh the saved SDPA cast and expansion overhead; at longer contexts or small batches, SDPA's overhead dominates. Whole-forward decode time also scales nearly linearly with batch size (18.7, 34.7, 64.3, 141.9 ms for b = 1, 2, 4, 8 at position 128), in part because bit-exactness requires per-row linear projections and `lm_head` (`_per_row` in `engine/graphs.py:33–35` re-reads the 466 MB `lm_head` weight matrix once per row because batched GEMMs round differently), and NCU shows these GEMVs already run at 78–81% of peak DRAM bandwidth.
>
> Second, host-side data movement remains a bottleneck between CUDA graph segments. Nsight Systems traces attribute 1,620.8 ms of host time in Burst (927 calls) and 2,180.8 ms in Pressure (1,747 calls) to `cudaMemcpyAsync`, with an additional 445.6 ms in `cudaStreamSynchronize` in Pressure. The likely cause is on-the-fly pageable CPU tensor creation in the forward hot path (`torch.tensor(...)` for token/position inputs at `engine/graphs.py:156` and slot/position indices at `engine/graphs.py:172–173`): pageable transfers synchronize with the stream and block the host until previously queued work drains, preventing CPU scheduling of the next step from overlapping GPU execution of the current step.
>
> Third, Colab T4 timing conditions drift across and within sessions. On unchanged code, baseline Burst p95 TTFT differed by 8.2% and baseline Pressure p95 worst gap by 25.3% between two sessions, and one sequence of three back-to-back clean replays drifted from 5390 to 6003 ms. We therefore base kernel attribution on same-session interleaved A/B measurements with fixed schedules (non-overlapping min/max intervals for `cached_scaled` on vs off) rather than comparing ratios from different runs. Profiling artifacts themselves also distort naive comparisons: nsys graph-node tracing inflated the Burst replay window to ~6.0 s versus ~5.0 s clean, and phase-mode per-SDPA CUDA event spans inflated `cached0` decode host times, so we do not use instrumented span self-times as latency evidence.

---

## 4. Notes for the 10-point live check (`evaluation.md` section 4)

Likely questions judges ask, with short factual answers backed by code and this data:

1. **"Where is `cached_scaled` used and why is it exact?"**
   - Only for single-token decode (`q == 1`) when `cache.kv32` is not None and model is FP16 with GQA (`engine/graphs.py:162`). Prefill (`q > 1`) and CPU stay on SDPA.
   - `kv32` stores FP32 K pre-multiplied by `k_factor = sqrt(attention scale)` and FP32 V repeated per query head; at decode each row computes `(q.float() * k_factor) @ K^T`, `softmax`, then `@ V` and casts back to FP16, sliced to that request's exact unpadded length (`engine/graphs.py:204–208`). Verified bit-identical to T4 SDPA over 4,155 sweep cases and to baseline tokens on all timed runs.
2. **"Why does `practice.py` report `exact=1.0` sometimes even when a variant is wrong?"**
   - If `baseline` is not among `--variants`, `practice.py` has no reference token list and sets `reference = None`, reporting `exact_fraction=1.0`. Our benchmark always includes `baseline` (`run_public_inputs.py` also auto-prepends `baseline` for this reason).
3. **"Why do `ablation` and `baseline` get non-zero latency scores on public traces?"**
   - Normalized score is `20 * min(1, B/(2T))`, so baseline parity gives 10/20 (family score 10/20) and a 2.60x/2.86x `ablation` exceeds the 2x threshold for full 20/20 on both public traces. Public traces are easy relative to the 2x bar; official points come from the 4 hidden Burst and 4 hidden Pressure traces, averaged within each family (`evaluation.md` lines 40–42).
4. **"Does `cached_scaled` risk OOM on hidden traces?"**
   - No: `kv32` is a fixed preallocated pool of `(28, 2, 16, 12, 832, 128)` FP32 values (4,369 MiB) created at engine construction before timed replays. Slots (`max_active 8 + PREFIX_SLOTS 8 = 16`) and `MAX_SEQ` (832) are fixed config constants, so peak allocated memory stayed at 7,837 MiB on both Burst and Pressure — about 7.5 GiB below T4's capacity.
5. **"Does toggling `DECODE_CACHED_SCALED` change the schedule?"**
   - Measured: no. All rounds of the interleaved A/B produced identical schedule hashes (`8157d460` Burst, `a35c18cc` Pressure) and `exact=1.0`.

## 5. Final checklist before submitting

- [ ] Stage and commit compact results (`git add` list below) — **do not `git add .`** before verifying `.gitignore` catches all `.ncu-rep` files.
- [ ] Update `report.pdf` with the tables above and paste-ready sections, and replace `<INSERT SUBMITTED COMMIT HASH AFTER COMMITTING>` with the final commit hash.
- [ ] Push to `origin main` and confirm the pushed commit on GitHub contains `submission.py`, `engine/`, `results/practice.json`, `results/public_inputs/`, `report.pdf`, and `README.md`.
- [ ] On a fresh Colab runtime, clone from GitHub at the submitted commit and run the three documented commands (or `profile_engine.ipynb` Section 1 with git URL) to confirm a clean end-to-end run.

Suggested `git add` command from repo root (`.gitignore` already excludes `*.ncu-rep`, `*.nsys-rep`, `*.sqlite`, `results/profile/*-trace.json` and `/profile-and-public.zip`):

```bash
git add .gitignore README.md profile_engine.ipynb report-evidence.md results/practice.json results/public_inputs results/profile
git status --short   # review before committing; verify no .ncu-rep or *-trace.json appears
```
